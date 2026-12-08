// 함수 원형 선언이 필요한 경우 
#include <stdio.h>
int sum(int a, int b);
void main() {
	printf("sum = %d", sum(10, 20)); // 실 매개변수
}
int sum(int a, int b) { // 형식 매개변수
	return(a + b);
}
