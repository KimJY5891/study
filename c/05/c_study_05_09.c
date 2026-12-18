// 지역 변수의 사용 예 01
#include <stdio.h>
void fcn1();
void main() {
	int i = 10; // 변수 i는 main() 함수 내부에 선언되어 main() 함수에서만 사용 가능한 지역변수
	printf("main i = %d \n", i);
	fcn1();
	printf("main i = %d \n",i);
}
void fcn1() {
	int i; // 변수 i는 fcn1() 함수 내부에 선언된 지역변수로, main() 함수의 변수 i와는 별개로 사용됨
	i = 20;
	printf("fcn1 i = %d \n", i);
}
/*
실행결과
main i = 10
fcn1 i = 20
main i = 10
*/
