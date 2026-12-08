// 함수의 원형이 필요 없는 경우
#include <stdio.h>
int sum(int a, int b) {// 피 호출 함수가 main()함수 이전에 정의됨
	return(a + b);
}

void main() {
	printf("sum = %d", sum(10, 20));
}
// sum = 30
